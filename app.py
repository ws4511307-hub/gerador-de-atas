import os
import time
import shutil
import subprocess
from datetime import datetime
from dotenv import load_dotenv
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from google import genai
from groq import Groq
import imageio_ffmpeg
from docx import Document

# 1. Carrega as chaves de API do arquivo .env (GEMINI_API_KEY e GROQ_API_KEY)
load_dotenv()
client = genai.Client() if os.getenv("GEMINI_API_KEY") else None
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY")) if os.getenv("GROQ_API_KEY") else None

# 2. Configuração das Pastas com caminho absoluto do Windows
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PASTA_ENTRADA = os.path.join(BASE_DIR, "gravacoes")
PASTA_SAIDA = os.path.join(BASE_DIR, "atas_prontas")
PASTA_PROCESSADOS = os.path.join(BASE_DIR, "processados")
EXTENSOES_ACEITAS = (".mp4", ".mkv", ".mov", ".avi", ".m4a", ".mp3", ".wav", ".ogg", ".webm")

PROMPT_ATA = """
Você é um Secretário Executivo sênior. Ouça esta gravação de reunião e gere uma Ata Profissional em português.
Use estritamente '##' para os títulos das seções e '*' para listas. Não use tabelas complexas.

Estruture exatamente assim:
## Resumo Executivo
(Um parágrafo objetivo explicando o propósito e o resultado geral da reunião)

## Principais Tópicos Discutidos
* (Tópico 1)
* (Tópico 2)

## Decisões Tomadas
* (Decisão aprovada 1)

## Plano de Ação e Tarefas
* [Responsável] - Descrição da tarefa (Prazo, se mencionado)
"""

def aguardar_arquivo_pronto(caminho_arquivo, timeout=60):
    """Garante que o Windows terminou de copiar/salvar o arquivo antes de ler."""
    tamanho_anterior = -1
    inicio = time.time()
    while time.time() - inicio < timeout:
        try:
            tamanho_atual = os.path.getsize(caminho_arquivo)
            if tamanho_atual > 0 and tamanho_atual == tamanho_anterior:
                with open(caminho_arquivo, "rb"):
                    return True
            tamanho_anterior = tamanho_atual
        except OSError:
            pass
        time.sleep(2)
    return os.path.exists(caminho_arquivo)

def salvar_em_word(texto_ata, caminho_saida, nome_original):
    """Cria um documento Word (.docx) formatado com o texto gerado pela IA."""
    doc = Document()
    
    data_hoje = datetime.now().strftime("%d/%m/%Y %H:%M")
    doc.add_heading("ATA DE REUNIÃO", level=0)
    doc.add_paragraph(f"Arquivo de origem: {nome_original} | Gerado em: {data_hoje}")
    doc.add_paragraph("-" * 50)
    
    for linha in texto_ata.split("\n"):
        linha_limpa = linha.strip()
        if not linha_limpa:
            continue
        if linha_limpa.startswith("## "):
            doc.add_heading(linha_limpa.replace("## ", ""), level=1)
        elif linha_limpa.startswith("### "):
            doc.add_heading(linha_limpa.replace("### ", ""), level=2)
        elif linha_limpa.startswith("* ") or linha_limpa.startswith("- "):
            doc.add_paragraph(linha_limpa[2:], style="List Bullet")
        else:
            doc.add_paragraph(linha_limpa)
            
    doc.save(caminho_saida)

def gerar_conteudo_com_retry(arquivo_nuvem, prompt, max_tentativas=3, espera_segundos=15):
    """Tenta gerar a ata 3 vezes no Gemini caso ocorra erro 503 (servidor ocupado)."""
    if not client:
        raise RuntimeError("GEMINI_API_KEY não configurada.")

    for tentativa in range(1, max_tentativas + 1):
        try:
            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=[arquivo_nuvem, prompt]
            )
            if response and response.text:
                return response.text
            raise RuntimeError("Resposta vazia do Gemini.")
        except Exception as e:
            erro_str = str(e)
            if ("503" in erro_str or "UNAVAILABLE" in erro_str or "high demand" in erro_str) and tentativa < max_tentativas:
                print(f"⚠️ Servidor do Google ocupado (Erro 503). Tentativa {tentativa}/{max_tentativas}. Aguardando {espera_segundos}s para tentar de novo...")
                time.sleep(espera_segundos)
            else:
                raise e

def preparar_audio_leve(caminho_completo):
    """Converte qualquer vídeo ou áudio pesado para MP3 mono 16kHz 48kbps (cabe até 1h em <25MB)."""
    caminho_audio_temp = os.path.join(BASE_DIR, f"temp_groq_{int(time.time())}.mp3")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg_exe, "-y", "-i", caminho_completo,
            "-vn", "-ac", "1", "-ar", "16000", "-ab", "48k",
            caminho_audio_temp
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )
    return caminho_audio_temp

def gerar_ata_com_groq(caminho_completo, prompt):
    """Segundo recurso: converte o áudio, transcreve com Whisper e redige a ata com LLM ativo."""
    if not groq_client:
        raise RuntimeError("GROQ_API_KEY não encontrada no arquivo .env.")

    caminho_audio_temp = None

    try:
        print("🔄 [Groq] Extraindo e otimizando áudio...")
        caminho_audio_temp = preparar_audio_leve(caminho_completo)

        print("🔄 [Groq] Transcrevendo áudio com Whisper...")
        with open(caminho_audio_temp, "rb") as f:
            transcricao = groq_client.audio.transcriptions.create(
                file=(os.path.basename(caminho_audio_temp), f.read()),
                model="whisper-large-v3",
                language="pt",
                response_format="text"
            )

        if not transcricao or not str(transcricao).strip():
            raise RuntimeError("A transcrição retornou vazia (verifique se o vídeo tem áudio).")

        print("🔄 [Groq] Redigindo a ata...")
        todos_modelos = [m.id for m in groq_client.models.list().data]
        modelos_texto = [
            m for m in todos_modelos
            if ("llama" in m.lower() or "qwen" in m.lower() or "gpt" in m.lower())
            and "guard" not in m.lower()
            and "whisper" not in m.lower()
        ]
        if not modelos_texto:
            modelos_texto = ["llama-3.1-8b-instant"]

        ultimo_erro = None
        for modelo in modelos_texto:
            try:
                resposta = groq_client.chat.completions.create(
                    model=modelo,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": f"Transcrição da reunião:\n\n{transcricao}"}
                    ],
                    temperature=0.3
                )
                if resposta.choices and resposta.choices[0].message.content:
                    return resposta.choices[0].message.content
            except Exception as err_modelo:
                ultimo_erro = err_modelo
                continue

        raise RuntimeError(f"Nenhum modelo de texto da Groq respondeu. Último erro: {ultimo_erro}")

    finally:
        if caminho_audio_temp and os.path.exists(caminho_audio_temp):
            try:
                os.remove(caminho_audio_temp)
            except Exception:
                pass

def processar_reuniao(caminho_arquivo):
    caminho_completo = os.path.abspath(caminho_arquivo)
    nome_arquivo = os.path.basename(caminho_completo)
    nome_sem_ext = os.path.splitext(nome_arquivo)[0]
    
    # Ignora arquivos temporários criados pelo próprio robô
    if nome_arquivo.startswith("temp_groq_"):
        return

    print(f"\n🎙️ Nova gravação detectada: {nome_arquivo}")
    print("1/4 - Aguardando o fim da cópia do arquivo...")
    if not aguardar_arquivo_pronto(caminho_completo):
        print(f"❌ Arquivo {nome_arquivo} não ficou disponível a tempo.")
        return

    arquivo_nuvem = None
    texto_ata = None

    # RECURSO 1: GEMINI (3 tentativas)
    try:
        if not client:
            raise RuntimeError("Chave do Gemini ausente.")

        print("2/4 - Enviando arquivo para o Gemini processar...")
        ext = os.path.splitext(nome_arquivo)[1].lower()
        mime_map = {
            ".mp4": "video/mp4",
            ".mkv": "video/x-matroska",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".webm": "video/webm",
            ".mp3": "audio/mp3",
            ".m4a": "audio/mp4",
            ".wav": "audio/wav",
            ".ogg": "audio/ogg",
        }
        mime = mime_map.get(ext, "video/mp4")

        with open(caminho_completo, "rb") as f:
            arquivo_nuvem = client.files.upload(file=f, config={"mime_type": mime})
        
        while arquivo_nuvem.state.name == "PROCESSING":
            time.sleep(5)
            arquivo_nuvem = client.files.get(name=arquivo_nuvem.name)

        if arquivo_nuvem.state.name == "FAILED":
            raise RuntimeError("O Google falhou ao processar o arquivo na nuvem.")

        print("3/4 - Ouvindo a reunião e redigindo a ata no Gemini...")
        texto_ata = gerar_conteudo_com_retry(arquivo_nuvem, PROMPT_ATA, max_tentativas=3)

    except Exception as e:
        print(f"⚠️ Gemini falhou após 3 tentativas ({e}).")
        print("🚀 Acionando Groq como segundo recurso...")
        try:
            texto_ata = gerar_ata_com_groq(caminho_completo, PROMPT_ATA)
        except Exception as erro_groq:
            print(f"❌ Erro ao processar {nome_arquivo} também na Groq: {erro_groq}")
            return
        
    finally:
        if arquivo_nuvem and client:
            try:
                client.files.delete(name=arquivo_nuvem.name)
            except Exception:
                pass

    # ETAPA FINAL: SALVAR WORD E MOVER ARQUIVO
    try:
        print("4/4 - Gerando arquivo Word e organizando pastas...")
        caminho_ata = os.path.join(PASTA_SAIDA, f"ATA_{nome_sem_ext}.docx")
        salvar_em_word(texto_ata, caminho_ata, nome_arquivo)
        
        destino_processado = os.path.join(PASTA_PROCESSADOS, nome_arquivo)
        if os.path.exists(destino_processado):
            destino_processado = os.path.join(PASTA_PROCESSADOS, f"{int(time.time())}_{nome_arquivo}")
        shutil.move(caminho_completo, destino_processado)
        
        print(f"✅ Concluído! Ata salva em: {caminho_ata}")
        print(f"📦 Gravação movida para: {destino_processado}\n")
        print("👀 Aguardando novos arquivos...")
    except Exception as e:
        print(f"❌ Erro ao salvar a ata de {nome_arquivo}: {e}")

class MonitorPasta(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory and event.src_path.lower().endswith(EXTENSOES_ACEITAS):
            processar_reuniao(event.src_path)

for pasta in [PASTA_ENTRADA, PASTA_SAIDA, PASTA_PROCESSADOS]:
    os.makedirs(pasta, exist_ok=True)
    
observador = Observer()
observador.schedule(MonitorPasta(), PASTA_ENTRADA, recursive=False)
observador.start()

print("🤖 Robô de Atas ativo (Gemini 3x -> Plano B Groq)!")
print(f"👉 Jogue suas gravações dentro da pasta: {PASTA_ENTRADA}")
print("Pressione Ctrl+C para encerrar.\n")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    observador.stop()
observador.join()