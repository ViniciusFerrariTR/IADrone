import streamlit as st
import cv2
import numpy as np
import google.generativeai as genai
from PIL import Image
import io
import json
import datetime

# --- CONFIGURAÇÃO DA PÁGINA (STREAMLIT) ---
st.set_page_config(
    page_title="Analisador de Solo (OpenCV + Gemini)",
    page_icon="🚜",
    layout="wide"
)

# --- 1. FUNÇÃO DE ANÁLISE (OPENCV K-MEANS) ---
# SUBSTITUÍMOS A FUNÇÃO ANTIGA POR ESTA

def analisar_com_opencv(image_pil):
    """
    Executa a segmentação por K-Means no OpenCV.
    
    Retorna:
    1. Um dicionário com os dados da análise.
    2. Uma imagem (array NumPy BGR) com a visualização.
    """
    
    # --- PARÂMETRO DE TREINAMENTO ---
    # K é o número de "clusters" de cor que o K-Means tentará encontrar.
    # Um K maior (ex: 8) é mais preciso, mas mais lento.
    # Um K menor (ex: 4) é mais rápido, mas agrupa mais cores.
    # 6 é um ótimo ponto de partida.
    K = 6
    # -----------------------------------

    # 1.1. Converter PIL Image para OpenCV (NumPy array)
    img_rgb = np.array(image_pil)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    
    # 1.2. Preparar dados para K-Means
    # Achatamos a imagem de (Altura, Largura, 3) para (Altura * Largura, 3)
    pixel_data = img_bgr.reshape((-1, 3))
    # Converter para float32, que é o que o K-Means espera
    pixel_data = np.float32(pixel_data)

    # 1.3. Definir critérios e executar K-Means
    # Critérios: parar após 100 iterações OU se a precisão (epsilon) for < 0.2
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    
    # Tentar 10 vezes com centros aleatórios diferentes e pegar o melhor resultado
    attempts = 10 
    
    # K-Means retorna:
    # compactness (não usamos), labels (a que cluster cada pixel pertence), centers (as K cores)
    compactness, labels, centers = cv2.kmeans(pixel_data, K, None, criteria, attempts, cv2.KMEANS_RANDOM_CENTERS)

    # 1.4. Classificar os K Centros (O "Mapeamento")
    
    # Converter os centros (que são BGR) para HSV para podermos classificá-los
    # Precisamos expandir o array para o cvtColor aceitar (de (K, 3) para (1, K, 3))
    centers_bgr = np.uint8(centers)
    centers_hsv = cv2.cvtColor(np.array([centers_bgr]), cv2.COLOR_BGR2HSV)[0]

    # Contadores de pixels para cada classe
    contagem_pixels = {
        "Plantada (verde)": 0,
        "Em plantio (solo exposto)": 0,
        "Seca / palhada": 0,
        "Não Classificado": 0
    }
    
    # Mapeamento de cores para a visualização (BGR)
    mapa_cores = {
        "Plantada (verde)": [0, 255, 0],       # Verde
        "Em plantio (solo exposto)": [42, 42, 165], # Marrom
        "Seca / palhada": [0, 255, 255],     # Amarelo
        "Não Classificado": [128, 128, 128] # Cinza
    }

    # Esta é a nova "Calibragem". É muito mais simples.
    # Nós só classificamos as K (ex: 6) cores centrais.
    cor_cluster = [] # A cor que pintaremos cada cluster
    
    for i in range(K):
        h, s, v = centers_hsv[i]
        
        # Regra do Verde (Matiz 35-85, Saturação > 40)
        # Pega verdes-claros e verdes-sombra
        if h >= 35 and h <= 85 and s > 40:
            classe = "Plantada (verde)"
        # Regra do Solo (Matiz 10-25, Saturação > 30)
        # Pega marrons e vermelhos-claros
        elif h >= 10 and h <= 25 and s > 30:
            classe = "Em plantio (solo exposto)"
        # Regra da Palha (Matiz 20-35, Saturação > 100)
        # Pega amarelos-claros
        elif h >= 20 and h <= 35 and s > 100:
            classe = "Seca / palhada"
        # Todo o resto
        else:
            classe = "Não Classificado"
            
        # Contar quantos pixels pertencem a este cluster
        contagem = np.count_nonzero(labels == i)
        contagem_pixels[classe] += contagem
        
        # Armazenar a cor de pintura para este cluster
        cor_cluster.append(mapa_cores[classe])

    # 1.5. Criar a Imagem de Visualização
    # Pegamos o array de cores (BGR) de cada cluster
    cores_mapeadas = np.array(cor_cluster, dtype=np.uint8)
    
    # Usamos o 'labels' para construir a imagem final
    # labels.flatten() é um array [0, 1, 4, 0, 2, 5, ...]
    # cores_mapeadas[labels.flatten()] substitui cada número pela cor BGR
    img_visualizacao = cores_mapeadas[labels.flatten()]
    
    # Remodelar de volta para as dimensões da imagem original
    img_visualizacao = img_visualizacao.reshape(img_bgr.shape)

    # 1.6. Montar o Dicionário de Saída (JSON)
    total_pixels = img_bgr.shape[0] * img_bgr.shape[1]
    
    distribuicao = {}
    distribuicao_detalhada = []
    
    for classe, contagem in contagem_pixels.items():
        percentual = (contagem / total_pixels) * 100
        distribuicao[classe] = percentual
        distribuicao_detalhada.append({
            "classe": classe,
            "percentual_cobertura": round(percentual, 2)
        })
        
    classe_dominante = max(distribuicao, key=distribuicao.get)

    output_dict = {
      "analise_id": f"opencv_kmeans_k{K}_{datetime.datetime.now().isoformat()}",
      "resumo_classificacao": {
        "classe_dominante": classe_dominante,
        "confianca_geral": "Alta (Baseado em K-Means)"
      },
      "distribuicao_detalhada": distribuicao_detalhada
    }
    
    return output_dict, img_visualizacao


# --- 2. FUNÇÃO DE ANÁLISE (GEMINI) ---
def analisar_com_gemini(api_key, image_pil):
    """
    Envia a imagem e um prompt para a API do Gemini Vision.
    """
    try:
        genai.configure(api_key=api_key)
        
        # Usando o modelo 'gemini-pro-vision' estável
        model = genai.GenerativeModel(model_name="gemini-pro-vision")
        
        prompt = """
        Você é um agrônomo especialista em sensoriamento remoto.
        Analise a imagem aérea de drone fornecida.
        
        Forneça uma descrição técnica curta (3-4 frases) focada em:
        1. O que você vê (ex: lote, vegetação, solo).
        2. Sinais de saúde da cultura ou problemas (ex: vigor, falhas, estresse).
        3. Uma recomendação de ação imediata para o agricultor.
        """
        
        # A API do Gemini Vision aceita objetos PIL Image diretamente
        response = model.generate_content([prompt, image_pil])
        return response.text
        
    except Exception as e:
        # Tenta extrair uma mensagem de erro mais clara da API
        if "API key" in str(e):
            return "Erro: A Chave API do Gemini é inválida ou expirou. Verifique seu arquivo 'secrets.toml'."
        # Lida com o erro de versão da biblioteca
        if "v1beta" in str(e) or "ListModels" in str(e):
             st.error(f"Erro de API do Gemini: {e}")
             st.error("PARECE QUE SUA BIBLIOTECA 'google-generativeai' ESTÁ DESATUALIZADA.")
             st.info("No seu terminal, pare o app (Ctrl+C) e rode: pip install --upgrade google-generativeai")
             return "Erro: A biblioteca do Google AI precisa ser atualizada."
        
        st.error(f"Erro ao chamar a API do Gemini: {e}")
        return None

# --- 3. INTERFACE DO USUÁRIO (STREAMLIT) ---

st.title("🚜 Analisador de Cobertura do Solo")
st.markdown("Faça o upload de uma imagem aérea (drone) para obter uma análise de IA (OpenCV K-Means + Gemini).")

# Tenta carregar a chave API do arquivo secrets.toml
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except:
    st.error("ERRO: Chave API do Gemini não encontrada. Crie o arquivo .streamlit/secrets.toml")
    api_key = None # Define como None para que a app não quebre

# --- Área de Upload ---
uploaded_file = st.file_uploader(
    "1. Escolha sua imagem de drone", 
    type=["jpg", "jpeg", "png", "avif", "webp"]
)

if uploaded_file is not None:
    # Ler a imagem para a memória como um objeto PIL
    image_pil = Image.open(uploaded_file)
    
    # Dividir a tela em 2 colunas: Original vs. Analisada
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image_pil, caption="Imagem Original", use_column_width=True)

    # Botão para iniciar a análise
    if st.button("🚀 Analisar Imagem!", use_container_width=True, type="primary"):
        if not api_key:
             st.error("Não é possível analisar sem uma Chave API do Gemini válida.")
        else:
            # Exibir "loading"
            with st.spinner("Processando... O K-Means está clusterizando e o Gemini está pensando..."):
                
                # --- Executar Análises ---
                opencv_data, opencv_visualizacao = analisar_com_opencv(image_pil)
                gemini_descricao = analisar_com_gemini(api_key, image_pil)
                
                # --- Mostrar Resultados do OpenCV ---
                with col2:
                    st.image(
                        opencv_visualizacao, 
                        caption="Análise OpenCV (K-Means K=6)", 
                        use_column_width=True,
                        channels="BGR" # Importante: Dizer ao Streamlit que é BGR
                    )

                st.divider()
                st.subheader("📊 Resultados da Análise")
                
                # Organizar resultados da análise em colunas
                res_col1, res_col2 = st.columns(2)
                
                with res_col1:
                    st.markdown("### 1. Descrição por IA (Gemini)")
                    if gemini_descricao:
                        st.markdown(gemini_descricao)
                
                with res_col2:
                    st.markdown("### 2. Dados de Cobertura (OpenCV K-Means)")
                    st.json(opencv_data)
                    
                    # Mostrar os percentuais de forma mais clara
                    st.markdown("#### Resumo dos Percentuais:")
                    for item in opencv_data['distribuicao_detalhada']:
                        st.write(f"**{item['classe']}**: {item['percentual_cobertura']}%")