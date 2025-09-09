import streamlit as st
import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import AzureOpenAI
from sklearn.metrics.pairwise import cosine_similarity
import time

# Load data and index
@st.cache_data
def load_data():
    df = pd.read_excel('datos/sentencias_pasadas.xlsx')
    index = faiss.read_index('datos/faiss_index')
    return df, index

df, index = load_data()

# Load SentenceTransformers model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Initialize two Azure Open AI clients for different models
client_o4_mini = AzureOpenAI(
    api_version="2024-12-01-preview",
    azure_endpoint="https://jrive-mfbuuxkd-eastus2.cognitiveservices.azure.com/",
    api_key="6uUS63gPZ0RFNghxvw45jiOMEz9EYvqGWPzj0Lpz9U6de4a6AgwRJQQJ99BIACHYHv6XJ3w3AAAAACOGC4MN"
)

client_gpt5_nano = AzureOpenAI(
    api_version="2025-04-01-preview",
    azure_endpoint="https://jrive-mfbuuxkd-eastus2.cognitiveservices.azure.com/",
    api_key="6uUS63gPZ0RFNghxvw45jiOMEz9EYvqGWPzj0Lpz9U6de4a6AgwRJQQJ99BIACHYHv6XJ3w3AAAAACOGC4MN"
)

# Dictionary to map model selection to client and model name
model_configs = {
    "o4-mini": {"client": client_o4_mini, "model_name": "o4-mini"},
    "gpt-5-nano": {"client": client_gpt5_nano, "model_name": "gpt-5-nano"}
}

# Dictionary to map user roles to prompt instructions
role_configs = {
    "Primaria": "Persona que estudia o tiene una escolaridad hasta de primaria. Comprende lenguaje sencillo, necesita ejemplos basados en cosas cotidianas.",
    "Secundaria": "Persona que estudia o tiene una escolaridad hasta de secundaria o bachillerato. Puede entender lenguaje un poco más complejo, pero sigue requiriendo profundización en los términos o conceptos complejos.",
    "Universitario": "Persona con escolaridad hasta de universidad. Es capaz de entender lenguaje complejo y términos técnicos, sin embargo, no significa que sea un experto en leyes."
}

# Initialize session state for chat history, model selection, and role selection
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = "o4-mini"  # Default model
if 'selected_role' not in st.session_state:
    st.session_state.selected_role = "Primaria"  # Default role

st.title("Caso 2")

# Model selection dropdown
st.sidebar.selectbox(
    "Seleccionar Modelo LLM:",
    options=["o4-mini", "gpt-5-nano"],
    key="selected_model",
    help="Elija el modelo que desea usar."
)

# Role selection dropdown
st.sidebar.selectbox(
    "Nivel Educativo",
    options=["Primaria", "Secundaria", "Universitario"],
    key="selected_role",
    help="Elija su nivel educativo para una atención más acorde y personalizada"
)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Interpretación Caso", "Chat", "Probar Precisión", "Mejoras Futuras"])

with tab1:
    st.markdown("""
        Para este caso es necesario aplicar RAG (Retrieval-Augmented Generation). Esta metodología permite que un LLM (Large Language Model) 
        pueda acceder a una base de datos vectorial. De esta manera se puede proveer contexto sobre dominios del conocimiento específico, que puede ser
        tan especializado como sea necesario.
        Para este caso los casos o demandas, las sentencias y los temas prensentes en el archivo de Excel, se guardarán en una base de datos vectorial
        creada con FAISS.
""")
    
    st.subheader("FAISS")
    st.markdown("""
        Es un conjunto de herramientas para realizar búsqueda o estimación de similaridad entre variables representadas como vectores.
        En lo casos de NLP (Natural Processing Language) la variable a estimar es el texto, que se representa utilizando vectores, a esto se le llama
        comúnmente Embeddings.
        Lo que hace FAISS es calcular distancias entre estos Embeddings, de manera que se pueda determinar si dos textos (representados en sus Embeddings) son similares o no.
""")
    st.link_button("https://github.com/facebookresearch/faiss", "https://github.com/facebookresearch/faiss")
    
    st.subheader("SentenceTransformers")
    st.markdown("""
        Como se mencionó anteriormente, para este proceso es necesario convertir o representar el texto de los casos y sentencias en forma de vector, 
        es decir, en embeddings. Se utilizó SentenceTransformers para este proceso, pues pone a disposición una gran cantidad de modelos y utiliadades para este fin.
        En este caso se utilizó el modelo all-MiniLM-L6-v2 que representa texto en vectores de dimensión 384.
""")
    st.link_button("https://sbert.net/", "https://sbert.net/")

    st.subheader("Guardado de base de datos vectorial")
    st.markdown("""Se muestra el código con el que se genera la base de datos vectorial basado en el archivo de Excel donde se encuentran
                    las demandas o casos y su resolución:""")
    st.code("""
        from sentence_transformers import SentenceTransformer
        import numpy as np
        import faiss
        import pandas as pd

        model = SentenceTransformer('all-MiniLM-L6-v2')

        def create_embeddings(texts):
            embeddings = model.encode(texts, convert_to_numpy=True)
            return embeddings

        def build_faiss_index(embeddings):
            dimension = embeddings.shape[1]
            index = faiss.IndexFlatL2(dimension)
            index.add(embeddings)
            return index

        df = pd.read_excel('datos/sentencias_pasadas.xlsx')

        df['combined_text'] = " Caso/Demanda/Sintesis: \n" + df['sintesis'] + " Resolution: \n" + df['resuelve'].fillna('') + " Tema/Subtema: \n" + df['Tema - subtema'].fillna('')

        embeddings = create_embeddings(df['combined_text'].tolist())
        faiss_index = build_faiss_index(embeddings)
        faiss.write_index(faiss_index, 'datos/faiss_index')
    """)

    st.subheader("Posibles Alternativas")
    st.markdown("""
        Aunque la solución aplicada en este caso fue utilizar FAISS + all-MiniLM-L6-v2, también es viable utilizar el servicio de búsqueda e indexación de Azure, llamado Azure Search Services junto
        con un modelo de embedding como text-embedding-ada-002 desplegado en Azure Machine Learning Studio. Esta solución alterna podría utilizarse si 
        no se desea desplegar infraestructura tan potente, por lo que el procesamiento más pesado sería realizado por cada uno de los servicios mencionados.
    """)

    st.subheader("Modelo LLM")
    st.markdown("""
        Los modelos de lenguaje disponibles para esta tarea son **o4-mini** y **gpt-5-nano**, ambos implementados a través de Azure OpenAI Services y disponibilizados con Azure AI Foundry. 
        El usuario puede seleccionar entre estos modelos mediante un menú desplegable en la barra lateral.
        - **o4-mini**: Un modelo optimizado para respuestas rápidas y eficientes, ideal para tareas generales.
        - **gpt-5-nano**: Un modelo más reciente con capacidades avanzadas, diseñado para manejar consultas complejas con mayor precisión.
        Se accede o utilizan los modelos de esta forma:
    """)

    st.code("""
        client_o4_mini = AzureOpenAI(
                            api_version="2024-12-01-preview",
                            azure_endpoint="https://jrive-mfbuuxkd-eastus2.cognitiveservices.azure.com/",
                            api_key=API_KEY
                        )

        client_gpt5_nano = AzureOpenAI(
                            api_version="2025-04-01-preview",
                            azure_endpoint="https://jrive-mfbuuxkd-eastus2.cognitiveservices.azure.com/",
                            api_key=API_KEY
                        )
    """)

    st.subheader("Selección de Rol de Usuario")
    st.markdown("""
        La aplicación permite seleccionar el tipo de usuario que interactúa con el sistema a través de un menú desplegable en la barra lateral. Los roles disponibles son:
        - **Primaria**: Respuestas en lenguaje sencillo, a nivel de un niño de primaria.
        - **Secundaria**: Respuestas en lenguaje sencillo pero ya incorporando algunas palabras más complejas, a nivel de un joven en secundaria.
        - **Universitario**: Respuestas formales y con lenguaje complejo, a nivel de un estudiante o graduado universitario.
    """)

    st.subheader("Chatbot - Abogabot")
    st.markdown("""
        Las consultas que tienen los usuarios se utilizan como parte de un prompt que se ha definido como:
    """)
    st.code("""
                <SISTEMA>
                    Eres un agente de servicio al cliente cuyo propósito es asesorar a personas con cierto rol o nivel educativo en consultas legales. Esto se te dará con la etiqueta <Nivel_Educativo>.
                    Estas consultas pueden ser relacionadas con casos previos que te seran dados bajo la etiqueta <Casos> o preguntas a nivel general 
                    para las que de todas formas puedes utilizar esos casos como contexto.
                    La pregunta del usuario se dará en la etiqueta <Pregunta>
                </SISTEMA>
                <Nivel_Educativo>
                    {role_configs[st.session_state.selected_role]}
                <Nivel_Educativo>
                <Casos>
                    {case_details}
                </Casos>
                <Pregunta>
                    {prompt}
                </Pregunta>
    """)
    st.markdown("Se realiza la petición al endpoint de esta manera:")
    st.code("""
        response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": full_prompt}]
                )
    """)

    st.header("Prueba del sistema - Casos específicos")
    st.markdown("""Se realizaron pruebas con casos específicos tanto con el prompt para obtener solo sentencias, como con el 
                chatbot en sí.""")
    
    st.image("img/d1p1.png")
    st.image("img/d1p2.png")
    st.image("img/d1p3.png")
    st.image("img/d1p4.png")
    st.image("img/d2p1.png")
    st.image("img/d2p2.png")
    st.image("img/d2p3.png")
    st.image("img/d2p4.png")
    st.image("img/d3p1.png")
    st.image("img/d3p2.png")
    st.image("img/d3p3.png")
    st.image("img/d3p4.png")
    st.image("img/d3p5.png")


    st.header("Prueba del sistema - Acoso escolar")
    st.markdown("""Se realiza la pregunta: ¿Cuál fue la sentencia del caso que habla de acoso escolar y cual era el detalle sobre él?""")
    st.subheader("Prueba con nivel educativo: Primaria")
    st.image("img/primaria_p1.png")
    st.subheader("Prueba con nivel educativo: Universitario")
    st.image("img/universitario_p1.png")
    st.image("img/universitario_p2.png")

    st.header("Prueba del sistema - PIAR")
    st.markdown("""Se realiza la pregunta: ¿existen casos que hablan sobre el PIAR, indique de que trataron los casos y
                    cuáles fueron sus sentencias?""")
    
    st.subheader("Prueba con nivel educativo: Secundaria")
    st.image("img/s1p1.png")
    st.image("img/s1p2.png")
    st.subheader("Prueba con nivel educativo: Universitario")
    st.image("img/u2p1.png")
    st.image("img/u2p2.png")

with tab2:
    st.title("Abogabot :robot:")
    

    chat_container = st.container()
    with chat_container:

        for role, message in st.session_state.chat_history:
            with st.chat_message(role):
                st.write(message)


    with st.container():
        if prompt := st.chat_input("Puede realizar preguntas sobre cuestiones legales:"):
            st.session_state.chat_history.append(("user", prompt))
            with chat_container.chat_message("user"):
                st.write(prompt)

            with st.spinner("Pensando ..."):

                query_embedding = model.encode([prompt], convert_to_numpy=True)
                

                distances, indices = index.search(query_embedding, k=3)
                relevant_cases = df.iloc[indices[0]]
                print(relevant_cases)

                query_terms = prompt.lower().split()
                filtered_cases = relevant_cases[
                    relevant_cases['sintesis'].str.lower().str.contains('|'.join(query_terms), na=False)
                ]
                if not filtered_cases.empty:
                    matched_indices = indices[0][:len(filtered_cases)]
                    case_details = "\n".join([f"Case {i}: Summary: {row['sintesis']} Resolution: {row['resuelve']}" 
                                            for i, (_, row) in enumerate(filtered_cases.iterrows(), 1)])
                    full_prompt = f"""<SISTEMA>
                                        Eres un agente de servicio al cliente cuyo propósito es asesorar a personas con cierto rol o nivel educativo en consultas legales. Esto se te dará con la etiqueta <Nivel_Educativo>.
                                        Estas consultas pueden ser relacionadas con casos previos que te seran dados bajo la etiqueta <Casos> o preguntas a nivel general 
                                        para las que de todas formas puedes utilizar esos casos como contexto.
                                        La pregunta del usuario se dará en la etiqueta <Pregunta>
                                    </SISTEMA>
                                    <Nivel_Educativo>
                                        {role_configs[st.session_state.selected_role]}
                                    <Nivel_Educativo>
                                    <Casos>
                                        {case_details}
                                    </Casos>
                                    <Pregunta>
                                        {prompt}
                                    </Pregunta>
                                    """
                else:
                    full_prompt = f"""<SISTEMA>
                                        Eres un agente de servicio al cliente cuyo propósito es asesorar a personas con cierto rol o nivel educativo en consultas legales. Esto se te dará con la etiqueta <Nivel_Educativo>.
                                        La pregunta del usuario se dará en la etiqueta <Pregunta>
                                    </SISTEMA>
                                    <Nivel_Educativo>
                                        {role_configs[st.session_state.selected_role]}
                                    <Nivel_Educativo>
                                    <Pregunta>
                                        {prompt}
                                    </Pregunta>
                                    """
                    matched_indices = np.array([])

                selected_model = st.session_state.selected_model
                client = model_configs[selected_model]["client"]
                model_name = model_configs[selected_model]["model_name"]
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": full_prompt}]
                )
                reply = response.choices[0].message.content
                st.session_state.chat_history.append(("assistant", f"Índices coincidentes:{matched_indices.tolist() if matched_indices.size > 0 else 'None'}\n{reply}"))
                with chat_container.chat_message("assistant"):
                    st.write(f"Índices coincidentes: {matched_indices.tolist() if matched_indices.size > 0 else 'None'}")
                    st.write(reply)

with tab3:
    st.title("Prueba del modelo")
    st.markdown("""
            Esta sección presenta una pequeña muestra que permite seleccionar un caso, el sistema realiza una predicción de sentencia y luego 
            se evalúa 
    """)
    demand_options = df['sintesis'].tolist()
    selected_demand = st.selectbox("Seleccione un caso para probar:", demand_options)
    
    if st.button("Probar precisión", disabled=False):
        with st.spinner("Calculando precisión..."):
            time.sleep(1)

            actual_case = df[df['sintesis'] == selected_demand].iloc[0]
            actual_resolution = actual_case['resuelve']

            query_embedding = model.encode([selected_demand], convert_to_numpy=True)
            distances, indices = index.search(query_embedding, k=1)
            top_case = df.iloc[indices[0][0]]
            matched_index = indices[0][0]

            case_detail = f"Summary: {top_case['sintesis']} Resolution: {top_case['resuelve']}"

            prompt = f"""<SISTEMA>
                                        Eres un agente de servicio al cliente cuyo propósito es asesorar a personas con cierto rol o nivel educativo en consultas legales. Esto se te dará con la etiqueta <Nivel_Educativo>.
                                        Tu propósito es comentarle al usuario cual es la sentencia ante un caso de entrada que será dado con la etiqueta  <Casos>.
                                        para las que de todas formas puedes utilizar esos casos como contexto.
                                        
                                    </SISTEMA>
                                    <Nivel_Educativo>
                                        {role_configs[st.session_state.selected_role]}
                                    <Nivel_Educativo>
                                    <Casos>
                                        {case_detail}
                                    </Casos>
                                    """
            
            selected_model = st.session_state.selected_model
            client = model_configs[selected_model]["client"]
            model_name = model_configs[selected_model]["model_name"]
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}]
            )
            predicted_resolution = response.choices[0].message.content

            actual_emb = model.encode([actual_resolution], convert_to_numpy=True)
            predicted_emb = model.encode([predicted_resolution], convert_to_numpy=True)
            similarity = cosine_similarity(actual_emb, predicted_emb)[0][0] * 100

            st.markdown(f"**Caso seleccionado:**\n  {selected_demand}")
            st.markdown(f"**Índice coincidente:**\n {matched_index}")
            st.markdown(f"**Sentencia real:**\n {actual_resolution}")
            st.markdown(f"**Sentencia dada por el modelo:**\n {predicted_resolution}")
            st.markdown(f"**Similitud Coseno:**\n {similarity:.2f}%")

with tab4:
    st.title("Mejoras Futuras")
    st.markdown("""
        Algunas mejoras que se podrían plantear a este desarrollo son las siguientes:
        - Empaquetar y preparar para desplegar la aplicación utilizando contenedores de Docker.
        - Desplegar mediante Azure Web App Services o una instancia de AWS.
        - No almacenar la base de datos vectorial localmente sino que conectarse con un almacenamiento cloud, como puede ser Azure Blob Storage o Amazon S3.
        - Realizar pruebas automatizadas para verificar diferentes opciones de prompt.
        - Hacer tunning de un modelo LLM con un conjunto de casos grande para que el modelo sea experto en leyes.
    """)