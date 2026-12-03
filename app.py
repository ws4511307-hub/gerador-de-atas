import os
import time
import tempfile
import subprocess
from datetime import datetime
import streamlit as st
from google import genai
from groq import Groq
import imageio_ffmpeg
from docx import Document

st.set_page_config(page_title="Gerador de Atas com IA", page_icon="🎙️", layout="centered")

client = genai.Client() if os.getenv("GEMINI_API_KEY") else None
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY")) if os.getenv("GROQ_API_KEY") else None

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

def gerar_docx_em_memoria(texto_ata, nome_original):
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
            
    temp_docx = tempfile.NamedTemporaryFile(delete=False, suffix=".docx")
    doc.save(temp_docx.name)
    return temp_docx.name

def gerar_conteudo_gemini(caminho_arquivo, mime_type, prompt, max_tentativas=3, espera_segundos=15):
    if not client:
        raise RuntimeError("GEMINI_API_KEY não configurada.")
    
    arquivo_nuvem = client.files.upload(file=caminho_arquivo, config={"mime_type": mime_type})
    
    while arquivo_nuvem.state.name == "PROCESSING":
        time.sleep(5)
        arquivo_nuvem = client.files.get(name=arquivo_nuvem.name)
        
    if arquivo_nuvem.state.name == "FAILED":
        raise RuntimeError("Falha no processamento do vídeo pelo Gemini.")

    try:
        for tentativa in range(1, max_tentativas + 1):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=[arquivo_nuvem, prompt]
                )
                if response and response.text:
                    return response.text
            except Exception as e:
                if ("503" in str(e) or "UNAVAILABLE" in str(e)) and tentativa < max_tentativas:
                    time.sleep(espera_segundos)
                else:
                    raise e
    finally:
        try:
            client.files.delete(name=arquivo_nuvem.name)
        except Exception:
            pass

def gerar_ata_com_groq(caminho_completo, prompt):
    if not groq_client:
        raise RuntimeError("GROQ_API_KEY não configurada.")

    caminho_audio_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3").name
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", caminho_completo, "-vn", "-ac", "1", "-ar", "16000", "-ab", "48k", caminho_audio_temp],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )

        with open(caminho_audio_temp, "rb") as f:
            transcricao = groq_client.audio.transcriptions.create(
                file=("audio.mp3", f.read()),
                model="whisper-large-v3",
                language="pt",
                response_format="text"
            )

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

        raise RuntimeError(f"Nenhum modelo da Groq respondeu. Último erro: {ultimo_erro}")
    finally:
        if os.path.exists(caminho_audio_temp):
            os.remove(caminho_audio_temp)

st.title("🎙️ Gerador Automático de Atas")
st.write("Envie a gravação de vídeo ou áudio da sua reunião para gerar uma ata estruturada em Word.")

arquivo_enviado = st.file_uploader(
    "Selecione o arquivo", 
    type=["mp4", "mkv", "mov", "avi", "m4a", "mp3", "wav", "ogg", "webm"]
)

if arquivo_enviado is not None:
    if st.button("Gerar Ata Profissional", type="primary"):
        ext = os.path.splitext(arquivo_enviado.name)[1].lower()
        nome_sem_ext = os.path.splitext(arquivo_enviado.name)[0]
        
        with st.status("Processando reunião...", expanded=True) as status:
            st.write("📥 Salvando arquivo temporariamente...")
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_input:
                temp_input.write(arquivo_enviado.read())
                caminho_temp = temp_input.name

            texto_ata = None
            try:
                st.write("🧠 Analisando gravação com Gemini...")
                texto_ata = gerar_conteudo_gemini(caminho_temp, arquivo_enviado.type or "video/mp4", PROMPT_ATA)
            except Exception as e_gemini:
                st.write(f"⚠️ Gemini indisponível ({e_gemini}). Acionando plano B (Groq + Whisper)...")
                try:
                    texto_ata = gerar_ata_com_groq(caminho_temp, PROMPT_ATA)
                except Exception as e_groq:
                    st.error(f"❌ Falha em ambos os serviços: {e_groq}")
            finally:
                if os.path.exists(caminho_temp):
                    os.remove(caminho_temp)

            if texto_ata:
                st.write("📄 Formatando documento Word...")
                caminho_docx = gerar_docx_em_memoria(texto_ata, arquivo_enviado.name)
                status.update(label="Ata concluída com sucesso!", state="complete", expanded=False)

                st.subheader("Prévia da Ata")
                st.markdown(texto_ata)

                with open(caminho_docx, "rb") as file_docx:
                    st.download_button(
                        label="⬇️ Baixar Ata em Word (.docx)",
                        data=file_docx,
                        file_name=f"Ata_{nome_sem_ext}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )
                os.remove(caminho_docx)
